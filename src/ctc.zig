//! Connectionist Temporal Classification (CTC) decoding & loss primitives for ASR
//! (Wav2Vec2 / Conformer-CTC / Parakeet / NeMo) and OCR (CRNN / SVTR / PaddleOCR):
//! - `ctcGreedyDecode` with per-token frame timestamps
//! - `ctcPrefixBeamSearch` (exact Graves/Hannun log-space blank/non-blank collapsing)
//! - `ctcLoss` (exact log-space forward-algorithm negative log-likelihood)
const std = @import("std");
const math = std.math;

pub inline fn logAddExp(a: f32, b: f32) f32 {
    if (math.isNegativeInf(a)) return b;
    if (math.isNegativeInf(b)) return a;
    if (a >= b) {
        return a + @as(f32, @floatCast(math.log1p(@exp(@as(f64, b - a)))));
    } else {
        return b + @as(f32, @floatCast(math.log1p(@exp(@as(f64, a - b)))));
    }
}

pub const GreedyResult = struct {
    tokens: []u32,
    timestamps: []usize,
    avg_log_prob: f32,

    pub fn deinit(self: *GreedyResult, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.timestamps);
        self.* = undefined;
    }
};

/// Best-path CTC greedy decoding over `[time_steps, vocab_size]` log-probabilities (or logits).
/// Collapses consecutive duplicate tokens, strips `blank_id`, and returns emitted tokens plus
/// the first frame timestamp of each emission.
pub fn ctcGreedyDecode(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    time_steps: usize,
    vocab_size: usize,
    blank_id: u32,
) !GreedyResult {
    if (vocab_size == 0) return error.InvalidArgument;
    const total = std.math.mul(usize, time_steps, vocab_size) catch return error.Overflow;
    if (log_probs.len < total) return error.InvalidArgument;

    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(allocator);
    var timestamps: std.ArrayList(usize) = .empty;
    errdefer timestamps.deinit(allocator);

    var prev: ?u32 = null;
    var lp_sum: f64 = 0.0;
    for (0..time_steps) |t| {
        const row = log_probs[t * vocab_size .. (t + 1) * vocab_size];
        var best_id: usize = 0;
        var best_val: f32 = -math.inf(f32);
        for (row, 0..) |v, i| {
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        lp_sum += best_val;
        const tok: u32 = @intCast(best_id);
        if (tok != blank_id and (prev == null or prev.? != tok)) {
            try tokens.append(allocator, tok);
            try timestamps.append(allocator, t);
        }
        prev = tok;
    }
    const avg_lp: f32 = if (time_steps > 0) @floatCast(lp_sum / @as(f64, @floatFromInt(time_steps))) else 0.0;
    return .{
        .tokens = try tokens.toOwnedSlice(allocator),
        .timestamps = try timestamps.toOwnedSlice(allocator),
        .avg_log_prob = avg_lp,
    };
}

pub const BeamHypothesis = struct {
    tokens: []u32,
    log_prob: f32,
};

pub fn deinitHypotheses(allocator: std.mem.Allocator, hyps: []BeamHypothesis) void {
    for (hyps) |h| allocator.free(h.tokens);
    allocator.free(hyps);
}

const PrefixEntry = struct {
    prefix: []u32,
    p_blank: f32,
    p_non_blank: f32,

    fn totalLogProb(self: PrefixEntry) f32 {
        return logAddExp(self.p_blank, self.p_non_blank);
    }

    fn greaterThan(_: void, a: PrefixEntry, b: PrefixEntry) bool {
        return a.totalLogProb() > b.totalLogProb();
    }
};

const TokScore = struct {
    id: u32,
    lp: f32,

    fn greaterThan(_: void, a: TokScore, b: TokScore) bool {
        return a.lp > b.lp;
    }
};

fn findPrefix(list: []PrefixEntry, prefix: []const u32) ?usize {
    for (list, 0..) |e, i| {
        if (std.mem.eql(u32, e.prefix, prefix)) return i;
    }
    return null;
}

fn upsertPrefix(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(PrefixEntry),
    prefix: []const u32,
    add_blank: f32,
    add_non_blank: f32,
) !void {
    if (findPrefix(list.items, prefix)) |idx| {
        list.items[idx].p_blank = logAddExp(list.items[idx].p_blank, add_blank);
        list.items[idx].p_non_blank = logAddExp(list.items[idx].p_non_blank, add_non_blank);
        return;
    }
    const owned = try allocator.dupe(u32, prefix);
    errdefer allocator.free(owned);
    try list.append(allocator, .{
        .prefix = owned,
        .p_blank = add_blank,
        .p_non_blank = add_non_blank,
    });
}

fn freePrefixList(allocator: std.mem.Allocator, list: *std.ArrayList(PrefixEntry)) void {
    for (list.items) |e| allocator.free(e.prefix);
    list.deinit(allocator);
}

/// Exact Graves/Hannun CTC Prefix Beam Search over `[time_steps, vocab_size]` log-probabilities.
/// Properly collapses blank and non-blank paths into identical label prefixes in log-space.
/// `top_k`: per-frame candidate pruning (`0` inspects full vocabulary; `blank_id` is always included).
pub fn ctcPrefixBeamSearch(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    time_steps: usize,
    vocab_size: usize,
    blank_id: u32,
    beam_width: usize,
    top_k: usize,
) ![]BeamHypothesis {
    if (vocab_size == 0 or beam_width == 0 or blank_id >= vocab_size) return error.InvalidArgument;
    const total = std.math.mul(usize, time_steps, vocab_size) catch return error.Overflow;
    if (log_probs.len < total) return error.InvalidArgument;

    const ninf = -math.inf(f32);
    var cur: std.ArrayList(PrefixEntry) = .empty;
    defer freePrefixList(allocator, &cur);
    try upsertPrefix(allocator, &cur, &.{}, 0.0, ninf);

    const cand_buf = try allocator.alloc(TokScore, vocab_size);
    defer allocator.free(cand_buf);
    var ext_buf: std.ArrayList(u32) = .empty;
    defer ext_buf.deinit(allocator);

    for (0..time_steps) |t| {
        const row = log_probs[t * vocab_size .. (t + 1) * vocab_size];
        for (row, 0..) |lp, i| cand_buf[i] = .{ .id = @intCast(i), .lp = lp };
        const n_cand = if (top_k > 0 and top_k < vocab_size) blk: {
            std.mem.sort(TokScore, cand_buf, {}, TokScore.greaterThan);
            var k = top_k;
            var has_blank = false;
            for (cand_buf[0..k]) |c| {
                if (c.id == blank_id) {
                    has_blank = true;
                    break;
                }
            }
            if (!has_blank) {
                cand_buf[k] = .{ .id = blank_id, .lp = row[blank_id] };
                k += 1;
            }
            break :blk k;
        } else vocab_size;

        var next: std.ArrayList(PrefixEntry) = .empty;
        errdefer freePrefixList(allocator, &next);

        for (cur.items) |beam| {
            const p_tot = beam.totalLogProb();
            for (cand_buf[0..n_cand]) |cand| {
                if (!math.isFinite(cand.lp)) continue;
                if (cand.id == blank_id) {
                    try upsertPrefix(allocator, &next, beam.prefix, p_tot + cand.lp, ninf);
                } else if (beam.prefix.len > 0 and cand.id == beam.prefix[beam.prefix.len - 1]) {
                    // Staying on same prefix without blank separator
                    try upsertPrefix(allocator, &next, beam.prefix, ninf, beam.p_non_blank + cand.lp);
                    // Extending with repeated label requires an intervening blank
                    if (math.isFinite(beam.p_blank)) {
                        ext_buf.clearRetainingCapacity();
                        try ext_buf.appendSlice(allocator, beam.prefix);
                        try ext_buf.append(allocator, cand.id);
                        try upsertPrefix(allocator, &next, ext_buf.items, ninf, beam.p_blank + cand.lp);
                    }
                } else {
                    ext_buf.clearRetainingCapacity();
                    try ext_buf.appendSlice(allocator, beam.prefix);
                    try ext_buf.append(allocator, cand.id);
                    try upsertPrefix(allocator, &next, ext_buf.items, ninf, p_tot + cand.lp);
                }
            }
        }

        std.mem.sort(PrefixEntry, next.items, {}, PrefixEntry.greaterThan);
        if (next.items.len > beam_width) {
            for (next.items[beam_width..]) |e| allocator.free(e.prefix);
            next.shrinkRetainingCapacity(beam_width);
        }
        freePrefixList(allocator, &cur);
        cur = next;
    }

    const out = try allocator.alloc(BeamHypothesis, cur.items.len);
    for (cur.items, 0..) |e, i| {
        out[i] = .{ .tokens = e.prefix, .log_prob = e.totalLogProb() };
    }
    // Ownership of `prefix` slices transferred to `out`; only free the container backing array.
    cur.deinit(allocator);
    cur = .empty;
    return out;
}

/// Exact log-space CTC forward-algorithm negative log-likelihood loss over `[time_steps, vocab_size]`
/// log-probabilities and target label sequence `targets` (which must not contain `blank_id`).
pub fn ctcLoss(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    time_steps: usize,
    vocab_size: usize,
    targets: []const u32,
    blank_id: u32,
) !f32 {
    if (vocab_size == 0 or blank_id >= vocab_size or time_steps == 0) return error.InvalidArgument;
    if (time_steps < targets.len) return error.InvalidArgument;
    const total = std.math.mul(usize, time_steps, vocab_size) catch return error.Overflow;
    if (log_probs.len < total) return error.InvalidArgument;
    for (targets) |t| {
        if (t >= vocab_size or t == blank_id) return error.InvalidArgument;
    }

    const s_len = 2 * targets.len + 1;
    const sym = try allocator.alloc(u32, s_len);
    defer allocator.free(sym);
    for (0..s_len) |i| {
        sym[i] = if ((i & 1) == 0) blank_id else targets[i / 2];
    }

    const ninf = -math.inf(f32);
    var prev = try allocator.alloc(f32, s_len);
    defer allocator.free(prev);
    var curr = try allocator.alloc(f32, s_len);
    defer allocator.free(curr);
    @memset(prev, ninf);

    prev[0] = log_probs[sym[0]];
    if (s_len > 1) prev[1] = log_probs[sym[1]];

    for (1..time_steps) |t| {
        const row = log_probs[t * vocab_size .. (t + 1) * vocab_size];
        @memset(curr, ninf);
        for (0..s_len) |s| {
            var acc = prev[s];
            if (s >= 1) acc = logAddExp(acc, prev[s - 1]);
            if (s >= 2 and sym[s] != blank_id and sym[s] != sym[s - 2]) {
                acc = logAddExp(acc, prev[s - 2]);
            }
            curr[s] = acc + row[sym[s]];
        }
        std.mem.swap([]f32, &prev, &curr);
    }

    const final_lp = if (s_len == 1) prev[0] else logAddExp(prev[s_len - 1], prev[s_len - 2]);
    return -final_lp;
}

test "ctcGreedyDecode, ctcPrefixBeamSearch, and ctcLoss exact alignment math" {
    const a = std.testing.allocator;
    // Vocab: 0=blank, 1='A', 2='B'. Frames: [A, A, blank, A, B, B] -> emits [1, 1, 2] at timestamps [0, 3, 4]
    const hi: f32 = -0.05;
    const lo: f32 = -5.0;
    const lps = [_]f32{
        lo, hi, lo, // t=0: A
        lo, hi, lo, // t=1: A (collapsed)
        hi, lo, lo, // t=2: blank
        lo, hi, lo, // t=3: A (new emission after blank!)
        lo, lo, hi, // t=4: B
        lo, lo, hi, // t=5: B (collapsed)
    };
    var g = try ctcGreedyDecode(a, &lps, 6, 3, 0);
    defer g.deinit(a);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 2 }, g.tokens);
    try std.testing.expectEqualSlices(usize, &.{ 0, 3, 4 }, g.timestamps);
    try std.testing.expectApproxEqAbs(hi, g.avg_log_prob, 1e-5);

    // Classic CTC beam-search superiority case: two paths ("A blank" + "blank A") beat single greedy "B B"!
    // Frame 0: P(blank)=0.4, P(A)=0.35, P(B)=0.25 -> wait make greedy pick B at both frames, while A+blank & blank+A sum higher!
    // Frame 0: P(blank)=0.35, P(A)=0.30, P(B)=0.35 (make B slightly highest: 0.36, blank=0.34, A=0.30)
    // Frame 1: P(blank)=0.34, P(A)=0.30, P(B)=0.36
    // Greedy picks [B, B] -> "B" with total CTC prob P(B,B)+P(B,blank)+P(blank,B) vs wait let's test prefix collapsing directly:
    // Frame 0: P(A)=0.45, P(blank)=0.55; Frame 1: P(A)=0.45, P(blank)=0.55 -> P("A") = 0.45*0.55 + 0.55*0.45 + 0.45*0.45 = 0.6975 > P("") = 0.55*0.55 = 0.3025!
    const tricky = [_]f32{
        @log(@as(f32, 0.55)), @log(@as(f32, 0.45)), -20.0,
        @log(@as(f32, 0.55)), @log(@as(f32, 0.45)), -20.0,
    };
    // Greedy emits empty "" (blank, blank), whereas prefix beam search sums all 3 paths for [1] ("A") and wins!
    var gt = try ctcGreedyDecode(a, &tricky, 2, 3, 0);
    defer gt.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), gt.tokens.len);

    const beams = try ctcPrefixBeamSearch(a, &tricky, 2, 3, 0, 4, 0);
    defer deinitHypotheses(a, beams);
    try std.testing.expect(beams.len >= 2);
    try std.testing.expectEqualSlices(u32, &.{1}, beams[0].tokens);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 0.6975)), beams[0].log_prob, 1e-4);

    // Exact CTC forward loss for target [1] must match -log(0.6975) to float precision!
    const loss = try ctcLoss(a, &tricky, 2, 3, &.{1}, 0);
    try std.testing.expectApproxEqAbs(-@log(@as(f32, 0.6975)), loss, 1e-4);
}
