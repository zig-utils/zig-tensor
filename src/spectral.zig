//! Spectral transforms for TTS & ASR: arbitrary-length real/complex DFT/FFT/iFFT (radix-2
//! Cooley-Tukey + exact small-N mixed/direct DFT for `n_fft=20` in Kokoro-82M iSTFTNet),
//! center-padded STFT, overlap-add iSTFT matching `torch.istft(..., center=True)`, and
//! Slaney/HTK Mel filterbanks.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const Complex = struct {
    re: f32,
    im: f32,
};

pub const WindowKind = enum {
    hann,
    hamming,
    blackman,
    rectangular,
};

pub const StftConfig = struct {
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    window: WindowKind = .hann,
    center: bool = true,
};

pub fn makeWindow(allocator: std.mem.Allocator, win_length: usize, n_fft: usize, kind: WindowKind) ![]f32 {
    if (win_length == 0 or win_length > n_fft) return error.InvalidArgument;
    const win = try allocator.alloc(f32, n_fft);
    @memset(win, 0.0);
    const pad_left = (n_fft - win_length) / 2;
    const denom: f64 = @floatFromInt(win_length);
    for (0..win_length) |i| {
        const phase = 2.0 * math.pi * @as(f64, @floatFromInt(i)) / denom;
        win[pad_left + i] = @floatCast(switch (kind) {
            .hann => 0.5 * (1.0 - @cos(phase)),
            .hamming => 0.54 - 0.46 * @cos(phase),
            .blackman => 0.42 - 0.5 * @cos(phase) + 0.08 * @cos(2.0 * phase),
            .rectangular => 1.0,
        });
    }
    return win;
}

inline fn isPow2(n: usize) bool {
    return n > 0 and (n & (n - 1)) == 0;
}

/// In-place radix-2 Cooley-Tukey FFT/iFFT (when `inverse` is true, divides by `N`).
fn fftPow2(buf: []Complex, inverse: bool) void {
    const n = buf.len;
    // Bit-reversal permutation
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            const tmp = buf[i];
            buf[i] = buf[j];
            buf[j] = tmp;
        }
    }

    var len: usize = 2;
    const sign: f64 = if (inverse) 1.0 else -1.0;
    while (len <= n) : (len <<= 1) {
        const ang = sign * 2.0 * math.pi / @as(f64, @floatFromInt(len));
        const wlen_re: f64 = @cos(ang);
        const wlen_im: f64 = @sin(ang);
        var i: usize = 0;
        while (i < n) : (i += len) {
            var w_re: f64 = 1.0;
            var w_im: f64 = 0.0;
            const half = len >> 1;
            for (0..half) |k| {
                const u = buf[i + k];
                const v0 = buf[i + k + half];
                const wr: f32 = @floatCast(w_re);
                const wi: f32 = @floatCast(w_im);
                const v_re = v0.re * wr - v0.im * wi;
                const v_im = v0.re * wi + v0.im * wr;
                buf[i + k] = .{ .re = u.re + v_re, .im = u.im + v_im };
                buf[i + k + half] = .{ .re = u.re - v_re, .im = u.im - v_im };
                const nw_re = w_re * wlen_re - w_im * wlen_im;
                const nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
        }
    }
    if (inverse) {
        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));
        for (buf) |*c| {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Reusable precomputed scratch/twiddle tables for fast zero-alloc per-frame `rfft`/`irfft`.
const RealFftPlan = struct {
    n_fft: usize,
    n_bins: usize,
    pow2: bool,
    scratch: []Complex,
    /// Precomputed `[n_bins, n_fft]` forward DFT cos/sin tables for non-power-of-2 sizes.
    fwd_cos: []f32,
    fwd_sin: []f32,
    /// Precomputed `[n_fft, n_bins]` inverse DFT cos/sin tables (weighted with Hermitian factors).
    inv_cos: []f32,
    inv_sin: []f32,

    fn init(allocator: std.mem.Allocator, n_fft: usize, need_inv: bool) !RealFftPlan {
        const n_bins = n_fft / 2 + 1;
        if (isPow2(n_fft)) {
            const scratch = try allocator.alloc(Complex, n_fft);
            return .{
                .n_fft = n_fft,
                .n_bins = n_bins,
                .pow2 = true,
                .scratch = scratch,
                .fwd_cos = &.{},
                .fwd_sin = &.{},
                .inv_cos = &.{},
                .inv_sin = &.{},
            };
        }
        var fwd_cos: []f32 = &.{};
        var fwd_sin: []f32 = &.{};
        var inv_cos: []f32 = &.{};
        var inv_sin: []f32 = &.{};
        errdefer {
            if (fwd_cos.len > 0) allocator.free(fwd_cos);
            if (fwd_sin.len > 0) allocator.free(fwd_sin);
            if (inv_cos.len > 0) allocator.free(inv_cos);
            if (inv_sin.len > 0) allocator.free(inv_sin);
        }
        if (!need_inv) {
            fwd_cos = try allocator.alloc(f32, n_bins * n_fft);
            fwd_sin = try allocator.alloc(f32, n_bins * n_fft);
            const inv_n = -2.0 * math.pi / @as(f64, @floatFromInt(n_fft));
            for (0..n_bins) |k| {
                const base = inv_n * @as(f64, @floatFromInt(k));
                for (0..n_fft) |t| {
                    const a = base * @as(f64, @floatFromInt(t));
                    fwd_cos[k * n_fft + t] = @floatCast(@cos(a));
                    fwd_sin[k * n_fft + t] = @floatCast(@sin(a));
                }
            }
        } else {
            inv_cos = try allocator.alloc(f32, n_fft * n_bins);
            inv_sin = try allocator.alloc(f32, n_fft * n_bins);
            const scale = 1.0 / @as(f64, @floatFromInt(n_fft));
            const two_pi_n = 2.0 * math.pi * scale;
            const has_nyquist = (n_fft % 2 == 0);
            for (0..n_fft) |t| {
                const t_ang = two_pi_n * @as(f64, @floatFromInt(t));
                for (0..n_bins) |k| {
                    const weight: f64 = if (k == 0 or (has_nyquist and k == n_bins - 1)) scale else 2.0 * scale;
                    const a = t_ang * @as(f64, @floatFromInt(k));
                    inv_cos[t * n_bins + k] = @floatCast(weight * @cos(a));
                    inv_sin[t * n_bins + k] = @floatCast(-weight * @sin(a));
                }
            }
        }
        return .{
            .n_fft = n_fft,
            .n_bins = n_bins,
            .pow2 = false,
            .scratch = &.{},
            .fwd_cos = fwd_cos,
            .fwd_sin = fwd_sin,
            .inv_cos = inv_cos,
            .inv_sin = inv_sin,
        };
    }

    fn deinit(self: *RealFftPlan, allocator: std.mem.Allocator) void {
        if (self.scratch.len > 0) allocator.free(self.scratch);
        if (self.fwd_cos.len > 0) allocator.free(self.fwd_cos);
        if (self.fwd_sin.len > 0) allocator.free(self.fwd_sin);
        if (self.inv_cos.len > 0) allocator.free(self.inv_cos);
        if (self.inv_sin.len > 0) allocator.free(self.inv_sin);
    }

    fn forward(self: *RealFftPlan, in: []const f32, out: []Complex) void {
        if (self.pow2) {
            for (0..self.n_fft) |i| self.scratch[i] = .{ .re = in[i], .im = 0.0 };
            fftPow2(self.scratch, false);
            @memcpy(out[0..self.n_bins], self.scratch[0..self.n_bins]);
            return;
        }
        for (0..self.n_bins) |k| {
            const c_row = self.fwd_cos[k * self.n_fft .. (k + 1) * self.n_fft];
            const s_row = self.fwd_sin[k * self.n_fft .. (k + 1) * self.n_fft];
            var re_v: Vec = @splat(0.0);
            var im_v: Vec = @splat(0.0);
            var t: usize = 0;
            while (t + VecLen <= self.n_fft) : (t += VecLen) {
                const xv: Vec = in[t..][0..VecLen].*;
                re_v = @mulAdd(Vec, xv, c_row[t..][0..VecLen].*, re_v);
                im_v = @mulAdd(Vec, xv, s_row[t..][0..VecLen].*, im_v);
            }
            var re: f32 = @reduce(.Add, re_v);
            var im: f32 = @reduce(.Add, im_v);
            while (t < self.n_fft) : (t += 1) {
                re += in[t] * c_row[t];
                im += in[t] * s_row[t];
            }
            out[k] = .{ .re = re, .im = im };
        }
    }

    fn inverse(self: *RealFftPlan, in: []const Complex, out: []f32) void {
        if (self.pow2) {
            for (0..self.n_bins) |k| self.scratch[k] = in[k];
            for (1..self.n_fft - self.n_bins + 1) |k| {
                const src = in[self.n_fft - (self.n_bins - 1 + k)];
                self.scratch[self.n_bins - 1 + k] = .{ .re = src.re, .im = -src.im };
            }
            fftPow2(self.scratch, true);
            for (0..self.n_fft) |i| out[i] = self.scratch[i].re;
            return;
        }
        for (0..self.n_fft) |t| {
            const c_row = self.inv_cos[t * self.n_bins .. (t + 1) * self.n_bins];
            const s_row = self.inv_sin[t * self.n_bins .. (t + 1) * self.n_bins];
            var sum: f32 = 0.0;
            for (0..self.n_bins) |k| {
                sum += in[k].re * c_row[k] + in[k].im * s_row[k];
            }
            out[t] = sum;
        }
    }
};

/// Real forward FFT: `in[n_fft]` -> `out[n_fft/2 + 1]` complex bins.
/// Handles power-of-2 sizes via radix-2 FFT and arbitrary sizes (such as Kokoro's `n_fft = 20`)
/// via exact pre-twiddled DFT.
pub fn rfft(allocator: std.mem.Allocator, in: []const f32, out: []Complex) !void {
    const n = in.len;
    if (n == 0) return error.InvalidArgument;
    const n_bins = n / 2 + 1;
    std.debug.assert(out.len >= n_bins);
    if (isPow2(n)) {
        const buf = try allocator.alloc(Complex, n);
        defer allocator.free(buf);
        for (0..n) |i| buf[i] = .{ .re = in[i], .im = 0.0 };
        fftPow2(buf, false);
        @memcpy(out[0..n_bins], buf[0..n_bins]);
        return;
    }
    const inv_n = -2.0 * math.pi / @as(f64, @floatFromInt(n));
    for (0..n_bins) |k| {
        var re: f64 = 0.0;
        var im: f64 = 0.0;
        const base = inv_n * @as(f64, @floatFromInt(k));
        for (0..n) |t| {
            const a = base * @as(f64, @floatFromInt(t));
            const v: f64 = in[t];
            re += v * @cos(a);
            im += v * @sin(a);
        }
        out[k] = .{ .re = @floatCast(re), .im = @floatCast(im) };
    }
}

/// Real inverse FFT: Hermitian `in[n_fft/2 + 1]` -> real `out[n_fft]`.
pub fn irfft(allocator: std.mem.Allocator, in: []const Complex, n_fft: usize, out: []f32) !void {
    if (n_fft == 0) return error.InvalidArgument;
    const n_bins = n_fft / 2 + 1;
    std.debug.assert(in.len >= n_bins and out.len >= n_fft);
    if (isPow2(n_fft)) {
        const buf = try allocator.alloc(Complex, n_fft);
        defer allocator.free(buf);
        for (0..n_bins) |k| buf[k] = in[k];
        for (1..n_fft - n_bins + 1) |k| {
            const src = in[n_fft - (n_bins - 1 + k)];
            buf[n_bins - 1 + k] = .{ .re = src.re, .im = -src.im };
        }
        fftPow2(buf, true);
        for (0..n_fft) |i| out[i] = buf[i].re;
        return;
    }
    // Exact Hermitian-symmetric inverse DFT (fast for small n_fft like 20 in Kokoro iSTFTNet)
    const scale = 1.0 / @as(f64, @floatFromInt(n_fft));
    const two_pi_n = 2.0 * math.pi * scale;
    const has_nyquist = (n_fft % 2 == 0);
    const last_pair = if (has_nyquist) n_bins - 1 else n_bins;
    for (0..n_fft) |t| {
        var sum: f64 = in[0].re;
        if (has_nyquist) {
            const nyq_sign: f64 = if ((t & 1) == 0) 1.0 else -1.0;
            sum += nyq_sign * in[n_bins - 1].re;
        }
        const t_ang = two_pi_n * @as(f64, @floatFromInt(t));
        for (1..last_pair) |k| {
            const a = t_ang * @as(f64, @floatFromInt(k));
            sum += 2.0 * (@as(f64, in[k].re) * @cos(a) - @as(f64, in[k].im) * @sin(a));
        }
        out[t] = @floatCast(sum * scale);
    }
}

/// Center-reflect STFT returning `[n_bins, n_frames]` complex spectrum.
pub fn stft(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    cfg: StftConfig,
) !struct { data: []Complex, n_bins: usize, n_frames: usize } {
    if (cfg.n_fft == 0 or cfg.hop_length == 0 or pcm.len == 0) return error.InvalidArgument;
    const pad: usize = if (cfg.center) cfg.n_fft / 2 else 0;
    const padded_len = pcm.len + 2 * pad;
    if (padded_len < cfg.n_fft) return error.InvalidArgument;
    const n_frames = (padded_len - cfg.n_fft) / cfg.hop_length + 1;
    const n_bins = cfg.n_fft / 2 + 1;

    const win = try makeWindow(allocator, cfg.win_length, cfg.n_fft, cfg.window);
    defer allocator.free(win);
    const frame_buf = try allocator.alloc(f32, cfg.n_fft);
    defer allocator.free(frame_buf);
    const spec_tmp = try allocator.alloc(Complex, n_bins);
    defer allocator.free(spec_tmp);
    var plan = try RealFftPlan.init(allocator, cfg.n_fft, false);
    defer plan.deinit(allocator);

    const out = try allocator.alloc(Complex, n_bins * n_frames);
    errdefer allocator.free(out);

    const pcm_len_i: isize = @intCast(pcm.len);
    const pad_i: isize = @intCast(pad);
    const n_fft_i: isize = @intCast(cfg.n_fft);

    for (0..n_frames) |f| {
        const start_i: isize = @as(isize, @intCast(f * cfg.hop_length)) - pad_i;
        if (start_i >= 0 and start_i + n_fft_i <= pcm_len_i) {
            const src = pcm[@intCast(start_i)..][0..cfg.n_fft];
            var i: usize = 0;
            while (i + VecLen <= cfg.n_fft) : (i += VecLen) {
                frame_buf[i..][0..VecLen].* = @as(Vec, src[i..][0..VecLen].*) * @as(Vec, win[i..][0..VecLen].*);
            }
            while (i < cfg.n_fft) : (i += 1) frame_buf[i] = src[i] * win[i];
        } else {
            for (0..cfg.n_fft) |i| {
                var idx = start_i + @as(isize, @intCast(i));
                if (pcm_len_i == 1) {
                    idx = 0;
                } else {
                    while (idx < 0 or idx >= pcm_len_i) {
                        if (idx < 0) idx = -idx;
                        if (idx >= pcm_len_i) idx = 2 * (pcm_len_i - 1) - idx;
                    }
                }
                frame_buf[i] = pcm[@intCast(idx)] * win[i];
            }
        }
        plan.forward(frame_buf, spec_tmp);
        for (0..n_bins) |b| {
            out[b * n_frames + f] = spec_tmp[b];
        }
    }
    return .{ .data = out, .n_bins = n_bins, .n_frames = n_frames };
}

/// Inverse STFT from `[n_bins, n_frames]` complex spectrum with overlap-add Hann normalization,
/// matching `torch.istft(..., center=True)`.
pub fn istftComplex(
    allocator: std.mem.Allocator,
    spec: []const Complex,
    n_frames: usize,
    cfg: StftConfig,
) ![]f32 {
    if (cfg.n_fft == 0 or cfg.hop_length == 0 or n_frames == 0) return error.InvalidArgument;
    const n_bins = cfg.n_fft / 2 + 1;
    std.debug.assert(spec.len >= n_bins * n_frames);

    const full_len = cfg.n_fft + (n_frames - 1) * cfg.hop_length;
    const y = try allocator.alloc(f32, full_len);
    defer allocator.free(y);
    @memset(y, 0.0);

    const win_sum = try allocator.alloc(f32, full_len);
    defer allocator.free(win_sum);
    @memset(win_sum, 0.0);

    const win = try makeWindow(allocator, cfg.win_length, cfg.n_fft, cfg.window);
    defer allocator.free(win);
    const frame_spec = try allocator.alloc(Complex, n_bins);
    defer allocator.free(frame_spec);
    const frame_pcm = try allocator.alloc(f32, cfg.n_fft);
    defer allocator.free(frame_pcm);
    var plan = try RealFftPlan.init(allocator, cfg.n_fft, true);
    defer plan.deinit(allocator);

    for (0..n_frames) |f| {
        for (0..n_bins) |b| frame_spec[b] = spec[b * n_frames + f];
        plan.inverse(frame_spec, frame_pcm);
        const base = f * cfg.hop_length;
        const y_seg = y[base .. base + cfg.n_fft];
        const ws_seg = win_sum[base .. base + cfg.n_fft];
        var i: usize = 0;
        while (i + VecLen <= cfg.n_fft) : (i += VecLen) {
            const wv: Vec = win[i..][0..VecLen].*;
            const fv: Vec = frame_pcm[i..][0..VecLen].*;
            y_seg[i..][0..VecLen].* = @mulAdd(Vec, fv, wv, y_seg[i..][0..VecLen].*);
            ws_seg[i..][0..VecLen].* = @mulAdd(Vec, wv, wv, ws_seg[i..][0..VecLen].*);
        }
        while (i < cfg.n_fft) : (i += 1) {
            const w = win[i];
            y_seg[i] += frame_pcm[i] * w;
            ws_seg[i] += w * w;
        }
    }

    for (0..full_len) |i| {
        if (win_sum[i] > 1e-8) {
            y[i] /= win_sum[i];
        }
    }

    const trim: usize = if (cfg.center) cfg.n_fft / 2 else 0;
    const out_len = if (full_len > 2 * trim) full_len - 2 * trim else 0;
    const out = try allocator.alloc(f32, out_len);
    @memcpy(out, y[trim .. trim + out_len]);
    return out;
}

/// Inverse STFT directly from magnitude `[n_bins, n_frames]` and phase angle (radians)
/// `[n_bins, n_frames]` (used by Kokoro-82M iSTFTNet vocoder!).
pub fn istftMagPhase(
    allocator: std.mem.Allocator,
    mag: []const f32,
    phase: []const f32,
    n_frames: usize,
    cfg: StftConfig,
) ![]f32 {
    const n_bins = cfg.n_fft / 2 + 1;
    const spec = try allocator.alloc(Complex, n_bins * n_frames);
    defer allocator.free(spec);
    for (0..n_bins * n_frames) |i| {
        const m = mag[i];
        const p = phase[i];
        spec[i] = .{ .re = m * @cos(p), .im = m * @sin(p) };
    }
    return istftComplex(allocator, spec, n_frames, cfg);
}

pub const MelScale = enum { slaney, htk };

/// Build a `[n_mels, n_fft/2 + 1]` triangular Mel filterbank matrix.
pub fn buildMelFilterbank(
    allocator: std.mem.Allocator,
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax_opt: ?f32,
    scale: MelScale,
) ![]f32 {
    const n_bins = n_fft / 2 + 1;
    const fmax: f64 = fmax_opt orelse @as(f64, @floatFromInt(sample_rate)) * 0.5;
    const fb = try allocator.alloc(f32, n_mels * n_bins);
    @memset(fb, 0.0);

    const mel_min = hzToMel(fmin, scale);
    const mel_max = hzToMel(fmax, scale);

    const mel_pts = try allocator.alloc(f64, n_mels + 2);
    defer allocator.free(mel_pts);
    for (0..n_mels + 2) |i| {
        const m = mel_min + (mel_max - mel_min) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        mel_pts[i] = melToHz(m, scale);
    }

    const sr_f: f64 = @floatFromInt(sample_rate);
    const n_fft_f: f64 = @floatFromInt(n_fft);
    for (0..n_mels) |m| {
        const f_l = mel_pts[m];
        const f_c = mel_pts[m + 1];
        const f_r = mel_pts[m + 2];
        const enorm: f64 = if (scale == .slaney) 2.0 / @max(f_r - f_l, 1e-12) else 1.0;
        for (0..n_bins) |b| {
            const freq = sr_f * @as(f64, @floatFromInt(b)) / n_fft_f;
            var w: f64 = 0.0;
            if (freq >= f_l and freq <= f_c and f_c > f_l) {
                w = (freq - f_l) / (f_c - f_l);
            } else if (freq > f_c and freq <= f_r and f_r > f_c) {
                w = (f_r - freq) / (f_r - f_c);
            }
            fb[m * n_bins + b] = @floatCast(w * enorm);
        }
    }
    return fb;
}

/// Compute Log-Mel spectrogram `[n_mels, n_frames]` from mono PCM.
/// Precomputes STFT magnitudes ONCE and exploits triangular filterbank sparsity.
pub fn logMelSpectrogram(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    cfg: StftConfig,
    n_mels: usize,
    fmin: f32,
    fmax: ?f32,
    scale: MelScale,
) !struct { data: []f32, n_mels: usize, n_frames: usize } {
    const s = try stft(allocator, pcm, cfg);
    defer allocator.free(s.data);
    const fb = try buildMelFilterbank(allocator, sample_rate, cfg.n_fft, n_mels, fmin, fmax, scale);
    defer allocator.free(fb);

    // Precompute magnitude matrix [n_bins, n_frames] ONCE instead of n_mels times!
    const mags = try allocator.alloc(f32, s.n_bins * s.n_frames);
    defer allocator.free(mags);
    for (s.data, 0..) |c, i| {
        mags[i] = @sqrt(c.re * c.re + c.im * c.im);
    }

    const out = try allocator.alloc(f32, n_mels * s.n_frames);
    for (0..n_mels) |m| {
        const frow = fb[m * s.n_bins .. (m + 1) * s.n_bins];
        // Find sparse non-zero bin span [b_first, b_last)
        var b_first: usize = 0;
        while (b_first < s.n_bins and frow[b_first] == 0.0) : (b_first += 1) {}
        var b_last: usize = s.n_bins;
        while (b_last > b_first and frow[b_last - 1] == 0.0) : (b_last -= 1) {}

        const out_row = out[m * s.n_frames .. (m + 1) * s.n_frames];
        @memset(out_row, 0.0);
        for (b_first..b_last) |b| {
            const w = frow[b];
            if (w == 0.0) continue;
            const wv: Vec = @splat(w);
            const mrow = mags[b * s.n_frames .. (b + 1) * s.n_frames];
            var f: usize = 0;
            while (f + VecLen <= s.n_frames) : (f += VecLen) {
                out_row[f..][0..VecLen].* = @mulAdd(Vec, wv, mrow[f..][0..VecLen].*, out_row[f..][0..VecLen].*);
            }
            while (f < s.n_frames) : (f += 1) out_row[f] += w * mrow[f];
        }
        const eps_v: Vec = @splat(1e-5);
        var f: usize = 0;
        while (f + VecLen <= s.n_frames) : (f += VecLen) {
            const cur: Vec = out_row[f..][0..VecLen].*;
            const lv: Vec = @log(@max(eps_v, cur));
            out_row[f..][0..VecLen].* = lv;
        }
        while (f < s.n_frames) : (f += 1) {
            out_row[f] = @log(@max(out_row[f], 1e-5));
        }
    }
    return .{ .data = out, .n_mels = n_mels, .n_frames = s.n_frames };
}

pub fn hzToMel(hz: f64, scale: MelScale) f64 {
    return switch (scale) {
        .htk => 2595.0 * @log10(1.0 + hz / 700.0),
        .slaney => blk: {
            const f_sp: f64 = 200.0 / 3.0;
            const min_log_hz: f64 = 1000.0;
            const min_log_mel: f64 = min_log_hz / f_sp;
            const logstep: f64 = @log(6.4) / 27.0;
            break :blk if (hz >= min_log_hz) min_log_mel + @log(hz / min_log_hz) / logstep else hz / f_sp;
        },
    };
}

pub fn melToHz(mel: f64, scale: MelScale) f64 {
    return switch (scale) {
        .htk => 700.0 * (math.pow(f64, 10.0, mel / 2595.0) - 1.0),
        .slaney => blk: {
            const f_sp: f64 = 200.0 / 3.0;
            const min_log_hz: f64 = 1000.0;
            const min_log_mel: f64 = min_log_hz / f_sp;
            const logstep: f64 = @log(6.4) / 27.0;
            break :blk if (mel >= min_log_mel) min_log_hz * @exp(logstep * (mel - min_log_mel)) else mel * f_sp;
        },
    };
}

/// Fast Griffin-Lim (with Nesterov momentum `0.99`) iterative phase reconstruction from a
/// magnitude spectrogram `[n_bins, n_frames]` -> mono PCM.
pub fn griffinLim(
    allocator: std.mem.Allocator,
    mag: []const f32,
    n_frames: usize,
    cfg: StftConfig,
    n_iters: usize,
) ![]f32 {
    if (n_frames == 0 or n_iters == 0) return error.InvalidArgument;
    const n_bins = cfg.n_fft / 2 + 1;
    const n_total = n_bins * n_frames;
    std.debug.assert(mag.len >= n_total);

    const spec = try allocator.alloc(Complex, n_total);
    defer allocator.free(spec);
    const prev_rebuilt = try allocator.alloc(Complex, n_total);
    defer allocator.free(prev_rebuilt);

    // Deterministic initial phase (avoids zero-phase impulse stacking)
    for (0..n_bins) |b| {
        for (0..n_frames) |f| {
            const idx = b * n_frames + f;
            const ang = @as(f32, @floatFromInt((b * 37 + f * 13) & 255)) * (2.0 * math.pi / 256.0);
            spec[idx] = .{ .re = mag[idx] * @cos(ang), .im = mag[idx] * @sin(ang) };
            prev_rebuilt[idx] = spec[idx];
        }
    }

    const momentum: f32 = 0.99;
    for (0..n_iters) |iter| {
        const wav = try istftComplex(allocator, spec, n_frames, cfg);
        defer allocator.free(wav);
        const rebuilt = try stft(allocator, wav, cfg);
        defer allocator.free(rebuilt.data);
        const common_frames = @min(n_frames, rebuilt.n_frames);

        for (0..n_bins) |b| {
            for (0..common_frames) |f| {
                const idx = b * n_frames + f;
                const cur = rebuilt.data[b * rebuilt.n_frames + f];
                var c = cur;
                if (iter > 0) {
                    c.re = cur.re + momentum * (cur.re - prev_rebuilt[idx].re);
                    c.im = cur.im + momentum * (cur.im - prev_rebuilt[idx].im);
                }
                prev_rebuilt[idx] = cur;
                const amp = @sqrt(c.re * c.re + c.im * c.im);
                if (amp > 1e-8) {
                    const s = mag[idx] / amp;
                    spec[idx] = .{ .re = c.re * s, .im = c.im * s };
                } else {
                    spec[idx] = .{ .re = mag[idx], .im = 0.0 };
                }
            }
        }
    }
    return istftComplex(allocator, spec, n_frames, cfg);
}

/// Zeroth-order modified Bessel function `I_0(x)` for Kaiser window design.
fn besselI0(x: f64) f64 {
    var sum: f64 = 1.0;
    var term: f64 = 1.0;
    const half_x = x * 0.5;
    var k: usize = 1;
    while (k <= 20) : (k += 1) {
        const kf: f64 = @floatFromInt(k);
        term *= (half_x / kf) * (half_x / kf);
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

/// Kaiser-windowed sinc anti-aliased audio resampler (`half_taps = 16` recommended).
/// Automatically applies a Nyquist anti-aliasing low-pass cutoff when downsampling.
pub fn resampleSinc(
    allocator: std.mem.Allocator,
    src: []const f32,
    src_rate: u32,
    dst_rate: u32,
    half_taps: usize,
) ![]f32 {
    if (src_rate == 0 or dst_rate == 0) return error.InvalidArgument;
    if (src.len == 0 or src_rate == dst_rate) return allocator.dupe(f32, src);

    const ratio: f64 = @as(f64, @floatFromInt(dst_rate)) / @as(f64, @floatFromInt(src_rate));
    const out_len: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(src.len)) * ratio))));
    const out = try allocator.alloc(f32, out_len);
    errdefer allocator.free(out);

    const inv_ratio = 1.0 / ratio;
    const cutoff: f64 = if (ratio < 1.0) ratio * 0.94 else 0.96;
    const beta: f64 = 6.0;
    const inv_i0_beta = 1.0 / besselI0(beta);
    const ht_u: usize = @max(4, @min(half_taps, 64));
    const ht: isize = @intCast(ht_u);
    const ht_f: f64 = @floatFromInt(ht);
    const src_len_i: isize = @intCast(src.len);

    // Precompute oversampled symmetric half-kernel LUT (256 entries per tap) so resampling
    // runs without per-tap `besselI0` / `@sin` / `@sqrt` transcendental calls!
    const steps_per_tap: usize = 256;
    const steps_f: f64 = @floatFromInt(steps_per_tap);
    const lut_len = ht_u * steps_per_tap + 2;
    const lut = try allocator.alloc(f32, lut_len);
    defer allocator.free(lut);
    for (0..lut_len - 1) |idx| {
        const dx = @as(f64, @floatFromInt(idx)) / steps_f;
        const u = dx / ht_f;
        if (u >= 1.0) {
            lut[idx] = 0.0;
        } else {
            const arg = math.pi * dx * cutoff;
            const sinc_v: f64 = if (arg < 1e-9) 1.0 else @sin(arg) / arg;
            const kaiser = besselI0(beta * @sqrt(@max(0.0, 1.0 - u * u))) * inv_i0_beta;
            lut[idx] = @floatCast(sinc_v * kaiser);
        }
    }
    lut[lut_len - 1] = 0.0;

    for (0..out_len) |i| {
        const center = @as(f64, @floatFromInt(i)) * inv_ratio;
        const center_i: isize = @intFromFloat(@floor(center));
        var acc: f64 = 0.0;
        var w_sum: f64 = 0.0;

        var k: isize = -ht + 1;
        while (k <= ht) : (k += 1) {
            const idx = center_i + k;
            if (idx < 0 or idx >= src_len_i) continue;
            const adx = @abs(center - @as(f64, @floatFromInt(idx)));
            if (adx >= ht_f) continue;
            const pos = adx * steps_f;
            const li: usize = @intFromFloat(pos);
            const frac = pos - @as(f64, @floatFromInt(li));
            const w = @as(f64, lut[li]) + frac * (@as(f64, lut[li + 1]) - @as(f64, lut[li]));
            acc += @as(f64, src[@intCast(idx)]) * w;
            w_sum += w;
        }
        out[i] = if (@abs(w_sum) > 1e-9) @floatCast(acc / w_sum) else 0.0;
    }
    return out;
}

/// First-order speech pre-emphasis filter in-place: `y[n] = x[n] - coeff * x[n - 1]` (typically `coeff = 0.97`).
pub fn preEmphasisInplace(x: []f32, coeff: f32) void {
    if (x.len <= 1) return;
    var i: usize = x.len - 1;
    while (i >= 1) : (i -= 1) {
        x[i] = x[i] - coeff * x[i - 1];
    }
}

/// Exact inverse first-order de-emphasis filter in-place: `y[n] = x[n] + coeff * y[n - 1]`.
pub fn deEmphasisInplace(x: []f32, coeff: f32) void {
    if (x.len <= 1) return;
    for (1..x.len) |i| {
        x[i] = x[i] + coeff * x[i - 1];
    }
}

/// Spectral flatness (Wiener entropy: geometric mean / arithmetic mean of a magnitude spectrum).
/// Values near `0.0` indicate tonal/voiced speech; values near `1.0` indicate white/unvoiced noise.
pub fn spectralFlatness(mag: []const f32) f32 {
    if (mag.len == 0) return 0.0;
    var log_sum: f64 = 0.0;
    var lin_sum: f64 = 0.0;
    for (mag) |m| {
        const v = @max(@as(f64, @abs(m)), 1e-12);
        log_sum += @log(v);
        lin_sum += v;
    }
    const n: f64 = @floatFromInt(mag.len);
    const arith = lin_sum / n;
    if (arith <= 1e-12) return 0.0;
    const geom = @exp(log_sum / n);
    return @floatCast(math.clamp(geom / arith, 0.0, 1.0));
}

/// Spectral centroid (center of mass of a magnitude spectrum in Hz).
pub fn spectralCentroid(mag: []const f32, sample_rate: u32, n_fft: usize) f32 {
    if (mag.len == 0 or sample_rate == 0 or n_fft == 0) return 0.0;
    const bin_hz = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(n_fft));
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (mag, 0..) |m, k| {
        const am = @abs(@as(f64, m));
        num += (@as(f64, @floatFromInt(k)) * bin_hz) * am;
        den += am;
    }
    if (den <= 1e-12) return 0.0;
    return @floatCast(num / den);
}

/// Second-order spectral bandwidth (spread around `centroid_hz` in Hz).
pub fn spectralBandwidth(mag: []const f32, sample_rate: u32, n_fft: usize, centroid_hz: f32) f32 {
    if (mag.len == 0 or sample_rate == 0 or n_fft == 0) return 0.0;
    const bin_hz = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(n_fft));
    const c: f64 = centroid_hz;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (mag, 0..) |m, k| {
        const am = @abs(@as(f64, m));
        const df = @as(f64, @floatFromInt(k)) * bin_hz - c;
        num += am * df * df;
        den += am;
    }
    if (den <= 1e-12) return 0.0;
    return @floatCast(@sqrt(num / den));
}

/// Spectral roll-off frequency (Hz) below which `roll_percent` (e.g. `0.85`) of total spectral
/// magnitude lies (matches `librosa.feature.spectral_rolloff`).
pub fn spectralRolloff(mag: []const f32, sample_rate: u32, n_fft: usize, roll_percent: f32) f32 {
    if (mag.len == 0 or sample_rate == 0 or n_fft == 0) return 0.0;
    const pct: f64 = math.clamp(@as(f64, roll_percent), 0.0, 1.0);
    var total: f64 = 0.0;
    for (mag) |m| total += @abs(@as(f64, m));
    if (total <= 1e-12) return 0.0;
    const target = total * pct;
    const bin_hz = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(n_fft));
    var cum: f64 = 0.0;
    for (mag, 0..) |m, k| {
        cum += @abs(@as(f64, m));
        if (cum >= target) return @floatCast(@as(f64, @floatFromInt(k)) * bin_hz);
    }
    return @floatCast(@as(f64, @floatFromInt(mag.len - 1)) * bin_hz);
}

/// Temporal regression derivative (HTK / Kaldi / torchaudio delta) over `[dim, n_frames]` features.
/// `half_width` (typically `2`) sets the regression window `[-half_width, +half_width]`.
/// Call twice on MFCCs to compute delta and delta-delta features.
pub fn deltaFeatures(
    allocator: std.mem.Allocator,
    feats: []const f32,
    dim: usize,
    n_frames: usize,
    half_width: usize,
) ![]f32 {
    const total = std.math.mul(usize, dim, n_frames) catch return error.Overflow;
    if (feats.len < total) return error.InvalidArgument;
    const out = try allocator.alloc(f32, total);
    if (total == 0) return out;
    if (n_frames <= 1) {
        @memset(out, 0.0);
        return out;
    }

    const hw = @max(@as(usize, 1), half_width);
    var denom_f: f64 = 0.0;
    for (1..hw + 1) |t| {
        const tf: f64 = @floatFromInt(t);
        denom_f += 2.0 * tf * tf;
    }
    const inv_denom: f32 = @floatCast(1.0 / denom_f);
    const max_f = n_frames - 1;

    for (0..dim) |d| {
        const src_row = feats[d * n_frames .. (d + 1) * n_frames];
        const dst_row = out[d * n_frames .. (d + 1) * n_frames];
        for (0..n_frames) |f| {
            var acc: f32 = 0.0;
            for (1..hw + 1) |t| {
                const f_plus = @min(max_f, f + t);
                const f_minus = if (f >= t) f - t else 0;
                acc += @as(f32, @floatFromInt(t)) * (src_row[f_plus] - src_row[f_minus]);
            }
            dst_row[f] = acc * inv_denom;
        }
    }
    return out;
}

/// Apply raised-cosine (half-Hann) fade-in and fade-out in-place to prevent TTS/audio clicks.
pub fn fadeInOutInplace(pcm: []f32, fade_in_samples: usize, fade_out_samples: usize) void {
    if (pcm.len == 0) return;
    const n_in = @min(fade_in_samples, pcm.len);
    if (n_in > 0) {
        const inv_n = math.pi / @as(f64, @floatFromInt(n_in));
        for (0..n_in) |i| {
            const gain: f32 = @floatCast(0.5 * (1.0 - @cos(@as(f64, @floatFromInt(i)) * inv_n)));
            pcm[i] *= gain;
        }
    }
    const n_out = @min(fade_out_samples, pcm.len);
    if (n_out > 0) {
        const inv_n = math.pi / @as(f64, @floatFromInt(n_out));
        const start = pcm.len - n_out;
        for (0..n_out) |i| {
            const gain: f32 = @floatCast(0.5 * (1.0 + @cos(@as(f64, @floatFromInt(i + 1)) * inv_n)));
            pcm[start + i] *= gain;
        }
    }
}

/// Compute STFT magnitude spectrogram `[n_bins, n_frames]` directly from mono PCM.
pub fn stftMagnitude(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    cfg: StftConfig,
) !struct { data: []f32, n_bins: usize, n_frames: usize } {
    const s = try stft(allocator, pcm, cfg);
    defer allocator.free(s.data);
    const mag = try allocator.alloc(f32, s.data.len);
    for (s.data, mag) |c, *m| m.* = @sqrt(c.re * c.re + c.im * c.im);
    return .{ .data = mag, .n_bins = s.n_bins, .n_frames = s.n_frames };
}

/// Orthonormal Type-II Discrete Cosine Transform (`out.len <= in.len`).
pub fn dctType2(in: []const f32, out: []f32) void {
    const n = in.len;
    const m = @min(out.len, n);
    if (n == 0 or m == 0) return;
    const nf: f64 = @floatFromInt(n);
    const s0 = @sqrt(1.0 / nf);
    const sk = @sqrt(2.0 / nf);
    const pi_over_n = math.pi / nf;
    for (0..m) |k| {
        const kf: f64 = @floatFromInt(k);
        var sum: f64 = 0.0;
        for (0..n) |i| {
            sum += @as(f64, in[i]) * @cos(pi_over_n * (@as(f64, @floatFromInt(i)) + 0.5) * kf);
        }
        out[k] = @floatCast(sum * (if (k == 0) s0 else sk));
    }
}

/// Compute Mel-Frequency Cepstral Coefficients `[n_mfcc, n_frames]` from mono PCM.
pub fn mfcc(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    cfg: StftConfig,
    n_mels: usize,
    n_mfcc: usize,
    fmin: f32,
    fmax: ?f32,
    scale: MelScale,
) !struct { data: []f32, n_mfcc: usize, n_frames: usize } {
    if (n_mfcc == 0 or n_mels == 0 or n_mfcc > n_mels) return error.InvalidArgument;
    const lm = try logMelSpectrogram(allocator, pcm, sample_rate, cfg, n_mels, fmin, fmax, scale);
    defer allocator.free(lm.data);

    // Precompute orthonormal DCT-II basis [n_mfcc, n_mels] ONCE across all frames
    const dct_basis = try allocator.alloc(f32, n_mfcc * n_mels);
    defer allocator.free(dct_basis);
    const nf: f64 = @floatFromInt(n_mels);
    const s0 = @sqrt(1.0 / nf);
    const sk = @sqrt(2.0 / nf);
    const pi_over_n = math.pi / nf;
    for (0..n_mfcc) |k| {
        const sc = if (k == 0) s0 else sk;
        const kf: f64 = @floatFromInt(k);
        for (0..n_mels) |m| {
            dct_basis[k * n_mels + m] = @floatCast(sc * @cos(pi_over_n * (@as(f64, @floatFromInt(m)) + 0.5) * kf));
        }
    }

    const out = try allocator.alloc(f32, n_mfcc * lm.n_frames);
    @memset(out, 0.0);
    for (0..n_mfcc) |k| {
        const out_row = out[k * lm.n_frames .. (k + 1) * lm.n_frames];
        const brow = dct_basis[k * n_mels .. (k + 1) * n_mels];
        for (0..n_mels) |m| {
            const w = brow[m];
            const wv: Vec = @splat(w);
            const mrow = lm.data[m * lm.n_frames .. (m + 1) * lm.n_frames];
            var f: usize = 0;
            while (f + VecLen <= lm.n_frames) : (f += VecLen) {
                out_row[f..][0..VecLen].* = @mulAdd(Vec, wv, mrow[f..][0..VecLen].*, out_row[f..][0..VecLen].*);
            }
            while (f < lm.n_frames) : (f += 1) out_row[f] += w * mrow[f];
        }
    }
    return .{ .data = out, .n_mfcc = n_mfcc, .n_frames = lm.n_frames };
}

/// Convert power spectrogram to decibels in-place: `10 * log10(max(x, 1e-10) / ref)`.
/// When `top_db` is set, clamps floor to `max(db) - top_db` (matching `librosa.power_to_db`).
pub fn powerToDbInplace(x: []f32, ref: f32, top_db: ?f32) void {
    if (x.len == 0) return;
    const inv_ref: f64 = 1.0 / @max(@as(f64, ref), 1e-10);
    var max_db: f32 = -math.inf(f32);
    for (x) |*v| {
        const p = @max(@as(f64, v.*), 1e-10);
        const db: f32 = @floatCast(10.0 * @log10(p * inv_ref));
        v.* = db;
        if (db > max_db) max_db = db;
    }
    if (top_db) |tdb| {
        if (tdb > 0.0 and math.isFinite(max_db)) {
            const floor_db = max_db - tdb;
            const fv: Vec = @splat(floor_db);
            var i: usize = 0;
            while (i + VecLen <= x.len) : (i += VecLen) {
                const cur: Vec = x[i..][0..VecLen].*;
                x[i..][0..VecLen].* = @max(cur, fv);
            }
            while (i < x.len) : (i += 1) {
                if (x[i] < floor_db) x[i] = floor_db;
            }
        }
    }
}

/// Convert decibels back to power in-place: `ref * 10^(x / 10)`.
pub fn dbToPowerInplace(x: []f32, ref: f32) void {
    const r: f64 = ref;
    for (x) |*v| {
        v.* = @floatCast(r * math.pow(f64, 10.0, @as(f64, v.*) * 0.1));
    }
}

/// SIMD Root-Mean-Square energy of an audio signal.
pub fn rmsEnergy(pcm: []const f32) f32 {
    if (pcm.len == 0) return 0.0;
    var sq_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= pcm.len) : (i += 4) {
        const fv: @Vector(4, f32) = pcm[i..][0..4].*;
        const dv: @Vector(4, f64) = fv;
        sq_v = @mulAdd(@Vector(4, f64), dv, dv, sq_v);
    }
    var sq: f64 = @reduce(.Add, sq_v);
    while (i < pcm.len) : (i += 1) {
        const d: f64 = pcm[i];
        sq += d * d;
    }
    return @floatCast(@sqrt(sq / @as(f64, @floatFromInt(pcm.len))));
}

/// Zero-crossing rate in `[0, 1]` (fraction of adjacent samples that change sign).
pub fn zeroCrossingRate(pcm: []const f32) f32 {
    if (pcm.len <= 1) return 0.0;
    var crossings: usize = 0;
    for (1..pcm.len) |i| {
        if ((pcm[i - 1] >= 0.0 and pcm[i] < 0.0) or (pcm[i - 1] < 0.0 and pcm[i] >= 0.0)) {
            crossings += 1;
        }
    }
    return @floatCast(@as(f64, @floatFromInt(crossings)) / @as(f64, @floatFromInt(pcm.len - 1)));
}

/// Peak-normalize PCM audio in-place to `target_peak` (e.g. `0.95`). Returns original peak amplitude.
pub fn peakNormalizeInplace(pcm: []f32, target_peak: f32) f32 {
    if (pcm.len == 0 or target_peak <= 0.0) return 0.0;
    var pv: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= pcm.len) : (i += VecLen) {
        const xv: Vec = pcm[i..][0..VecLen].*;
        pv = @max(pv, @abs(xv));
    }
    var peak: f32 = @reduce(.Max, pv);
    while (i < pcm.len) : (i += 1) {
        const av = @abs(pcm[i]);
        if (av > peak) peak = av;
    }
    if (peak <= 1e-9 or !math.isFinite(peak)) return peak;
    const gain = target_peak / peak;
    const gv: Vec = @splat(gain);
    i = 0;
    while (i + VecLen <= pcm.len) : (i += VecLen) {
        const xv: Vec = pcm[i..][0..VecLen].*;
        pcm[i..][0..VecLen].* = xv * gv;
    }
    while (i < pcm.len) : (i += 1) pcm[i] *= gain;
    return peak;
}

/// Zero-copy trim of leading and trailing frames whose RMS falls below `threshold_db` (e.g. `-40.0` dB).
pub fn trimSilence(pcm: []const f32, threshold_db: f32, frame_len_raw: usize) []const f32 {
    if (pcm.len == 0) return pcm;
    const frame_len = @max(1, @min(frame_len_raw, pcm.len));
    const lin_thresh: f32 = @floatCast(math.pow(f64, 10.0, @as(f64, threshold_db) / 20.0));

    var start: usize = 0;
    while (start < pcm.len) : (start += frame_len) {
        const end = @min(pcm.len, start + frame_len);
        if (rmsEnergy(pcm[start..end]) >= lin_thresh) break;
    }
    if (start >= pcm.len) return pcm[0..0];

    var end: usize = pcm.len;
    while (end > start) {
        const seg_start = if (end > start + frame_len) end - frame_len else start;
        if (rmsEnergy(pcm[seg_start..end]) >= lin_thresh) break;
        end = seg_start;
    }
    return pcm[start..end];
}

/// YIN fundamental frequency (F0) estimator with cumulative mean normalized difference and
/// parabolic sub-sample interpolation. Returns `null` for unvoiced/silent frames.
pub fn estimatePitchYin(
    allocator: std.mem.Allocator,
    frame: []const f32,
    sample_rate: u32,
    fmin: f32,
    fmax: f32,
    threshold: f32,
) !?f32 {
    if (sample_rate == 0 or fmin <= 0.0 or fmax <= fmin) return error.InvalidArgument;
    const sr: f64 = @floatFromInt(sample_rate);
    const tau_min: usize = @max(2, @as(usize, @intFromFloat(@floor(sr / @as(f64, fmax)))));
    const tau_max_raw: usize = @as(usize, @intFromFloat(@ceil(sr / @as(f64, fmin))));
    const half_n = frame.len / 2;
    const tau_max = @min(tau_max_raw, half_n);
    if (tau_min >= tau_max or half_n < 4) return null;

    const cmndf = try allocator.alloc(f32, tau_max + 1);
    defer allocator.free(cmndf);
    cmndf[0] = 1.0;

    var running_sum: f64 = 0.0;
    for (1..tau_max + 1) |tau| {
        var diff_v: Vec = @splat(0.0);
        var j: usize = 0;
        while (j + VecLen <= half_n) : (j += VecLen) {
            const a: Vec = frame[j..][0..VecLen].*;
            const b: Vec = frame[j + tau ..][0..VecLen].*;
            const d = a - b;
            diff_v = @mulAdd(Vec, d, d, diff_v);
        }
        var diff: f64 = @reduce(.Add, diff_v);
        while (j < half_n) : (j += 1) {
            const d = @as(f64, frame[j]) - @as(f64, frame[j + tau]);
            diff += d * d;
        }
        running_sum += diff;
        cmndf[tau] = if (running_sum > 1e-12)
            @floatCast(diff * @as(f64, @floatFromInt(tau)) / running_sum)
        else
            1.0;
    }

    var best_tau: ?usize = null;
    var tau = tau_min;
    while (tau <= tau_max) : (tau += 1) {
        if (cmndf[tau] < threshold) {
            while (tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]) : (tau += 1) {}
            best_tau = tau;
            break;
        }
    }
    const t0 = best_tau orelse return null;

    // Parabolic interpolation around local minimum t0
    var refined_tau: f64 = @floatFromInt(t0);
    if (t0 > tau_min and t0 < tau_max) {
        const s0: f64 = cmndf[t0 - 1];
        const s1: f64 = cmndf[t0];
        const s2: f64 = cmndf[t0 + 1];
        const denom = 2.0 * (s0 - 2.0 * s1 + s2);
        if (@abs(denom) > 1e-12) {
            refined_tau += math.clamp((s0 - s2) / denom, -0.5, 0.5);
        }
    }
    if (refined_tau <= 0.0) return null;
    return @floatCast(sr / refined_tau);
}

test "preEmphasis and deEmphasis invert exactly and spectralFlatness separates tone vs noise" {
    var x = [_]f32{ 0.1, -0.4, 0.8, 0.25, -0.6, 0.5, -0.1, 0.3 };
    const orig = x;
    preEmphasisInplace(&x, 0.97);
    deEmphasisInplace(&x, 0.97);
    for (0..x.len) |i| {
        try std.testing.expectApproxEqAbs(orig[i], x[i], 1e-5);
    }

    var tone: [64]f32 = @splat(1e-4);
    tone[8] = 1.0;
    var flat: [64]f32 = @splat(0.5);
    try std.testing.expect(spectralFlatness(&tone) < 0.05);
    try std.testing.expect(spectralFlatness(&flat) > 0.99);
}

test "STFT -> iSTFT exact round-trip for n_fft=20 (Kokoro) and n_fft=256" {
    const a = std.testing.allocator;
    var pcm: [512]f32 = undefined;
    for (0..pcm.len) |i| {
        const t = @as(f32, @floatFromInt(i)) / 24000.0;
        pcm[i] = 0.5 * @sin(2.0 * math.pi * 440.0 * t) + 0.25 * @cos(2.0 * math.pi * 1100.0 * t);
    }

    for ([_]StftConfig{
        .{ .n_fft = 20, .hop_length = 5, .win_length = 20, .center = true },
        .{ .n_fft = 256, .hop_length = 64, .win_length = 256, .center = true },
    }) |cfg| {
        const s = try stft(a, &pcm, cfg);
        defer a.free(s.data);
        const rec = try istftComplex(a, s.data, s.n_frames, cfg);
        defer a.free(rec);
        try std.testing.expectEqual((s.n_frames - 1) * cfg.hop_length, rec.len);
        var max_err: f32 = 0.0;
        for (0..rec.len) |i| max_err = @max(max_err, @abs(pcm[i] - rec[i]));
        try std.testing.expect(max_err < 1e-4);
    }
}

test "resampleSinc preserves 440Hz tone across 22050 -> 24000 and 48000 -> 24000" {
    const a = std.testing.allocator;
    var s22: [1102]f32 = undefined;
    for (0..s22.len) |i| {
        s22[i] = @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 22050.0);
    }
    const up = try resampleSinc(a, &s22, 22050, 24000, 16);
    defer a.free(up);
    try std.testing.expectEqual(@as(usize, 1199), up.len);
    // Interior samples (away from boundary window) must closely match analytic 440Hz at 24kHz
    var max_err: f32 = 0.0;
    for (64..up.len - 64) |i| {
        const exp_v = @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 24000.0);
        max_err = @max(max_err, @abs(up[i] - exp_v));
    }
    try std.testing.expect(max_err < 0.015);
}

test "griffinLim reconstructs bounded periodic waveform from magnitude spectrogram" {
    const a = std.testing.allocator;
    var pcm: [512]f32 = undefined;
    for (0..pcm.len) |i| pcm[i] = 0.5 * @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 24000.0);
    const cfg = StftConfig{ .n_fft = 128, .hop_length = 32, .win_length = 128, .center = true };
    const s = try stft(a, &pcm, cfg);
    defer a.free(s.data);
    const mag = try a.alloc(f32, s.n_bins * s.n_frames);
    defer a.free(mag);
    for (s.data, 0..) |c, i| mag[i] = @sqrt(c.re * c.re + c.im * c.im);

    const rec = try griffinLim(a, mag, s.n_frames, cfg, 8);
    defer a.free(rec);
    try std.testing.expect(rec.len >= 400);
    var energy: f64 = 0.0;
    for (rec) |v| {
        try std.testing.expect(math.isFinite(v));
        energy += @as(f64, v) * @as(f64, v);
    }
    try std.testing.expect(energy > 5.0);
}

test "makeWindow kinds, zero-length FFT errors, and logMelSpectrogram parity" {
    const a = std.testing.allocator;
    var empty_out: [1]Complex = undefined;
    var empty_pcm: [1]f32 = undefined;
    try std.testing.expectError(error.InvalidArgument, rfft(a, &.{}, &empty_out));
    try std.testing.expectError(error.InvalidArgument, irfft(a, &empty_out, 0, &empty_pcm));

    const rect = try makeWindow(a, 16, 16, .rectangular);
    defer a.free(rect);
    for (rect) |v| try std.testing.expectEqual(@as(f32, 1.0), v);

    const blk = try makeWindow(a, 16, 16, .blackman);
    defer a.free(blk);
    try std.testing.expect(blk[0] < 1e-3 and blk[8] > 0.99);

    var pcm: [1024]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = 0.5 * @sin(2.0 * math.pi * 880.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const mel = try logMelSpectrogram(a, &pcm, 16000, .{ .n_fft = 256, .hop_length = 64, .win_length = 256 }, 40, 0.0, 8000.0, .slaney);
    defer a.free(mel.data);
    try std.testing.expectEqual(@as(usize, 40), mel.n_mels);
    try std.testing.expect(mel.n_frames > 0);
    for (mel.data) |v| try std.testing.expect(math.isFinite(v));

    // Downsampling 48kHz -> 24kHz preserves 440Hz tone
    var s48: [1200]f32 = undefined;
    for (&s48, 0..) |*v, i| v.* = @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 48000.0);
    const down = try resampleSinc(a, &s48, 48000, 24000, 16);
    defer a.free(down);
    try std.testing.expectEqual(@as(usize, 600), down.len);
    var max_err: f32 = 0.0;
    for (48..down.len - 48) |i| {
        const want = @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 24000.0);
        max_err = @max(max_err, @abs(down[i] - want));
    }
    try std.testing.expect(max_err < 0.015);
}

test "MFCC, DCT-II Parseval energy, power/dB, RMS/ZCR, peakNormalize, trimSilence, and YIN pitch" {
    const a = std.testing.allocator;

    // Orthonormal DCT-II preserves L2 energy (Parseval's theorem)
    const sig = [_]f32{ 1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 0.0, -0.5 };
    var dct_out: [8]f32 = undefined;
    dctType2(&sig, &dct_out);
    var e_in: f32 = 0.0;
    var e_out: f32 = 0.0;
    for (sig, dct_out) |x, y| {
        e_in += x * x;
        e_out += y * y;
    }
    try std.testing.expectApproxEqAbs(e_in, e_out, 1e-4);

    // powerToDb -> dbToPower round-trip
    var pwr = [_]f32{ 0.01, 0.1, 1.0, 10.0, 100.0 };
    const pwr_orig = pwr;
    powerToDbInplace(&pwr, 1.0, null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), pwr[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), pwr[4], 1e-4);
    dbToPowerInplace(&pwr, 1.0);
    for (pwr_orig, pwr) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-3);

    // MFCC + YIN F0 on clean 220 Hz sine wave at 16 kHz
    var tone: [1024]f32 = undefined;
    for (&tone, 0..) |*v, i| v.* = 0.5 * @sin(2.0 * math.pi * 220.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const m = try mfcc(a, &tone, 16000, .{ .n_fft = 256, .hop_length = 64, .win_length = 256 }, 40, 13, 0.0, 8000.0, .slaney);
    defer a.free(m.data);
    try std.testing.expectEqual(@as(usize, 13), m.n_mfcc);
    try std.testing.expect(m.n_frames > 0);
    for (m.data) |v| try std.testing.expect(math.isFinite(v));

    const f0 = (try estimatePitchYin(a, &tone, 16000, 60.0, 600.0, 0.15)).?;
    try std.testing.expectApproxEqAbs(@as(f32, 220.0), f0, 1.0);

    // RMS, ZCR, peakNormalize, trimSilence
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / @sqrt(2.0)), rmsEnergy(&tone), 0.02);
    try std.testing.expect(zeroCrossingRate(&tone) > 0.02 and zeroCrossingRate(&tone) < 0.04);

    var padded: [64]f32 = @splat(0.0);
    for (16..48) |i| padded[i] = 0.4;
    const trimmed = trimSilence(&padded, -20.0, 8);
    try std.testing.expectEqual(@as(usize, 32), trimmed.len);

    const orig_peak = peakNormalizeInplace(&padded, 0.8);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), orig_peak, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), padded[20], 1e-5);
}

test "spectralCentroid/Bandwidth/Rolloff, deltaFeatures, fadeInOut, and stftMagnitude" {
    const a = std.testing.allocator;

    // Single impulse at bin 16 of n_fft=256 @ 16kHz -> exact bin frequency 1000 Hz
    var spec: [129]f32 = @splat(0.0);
    spec[16] = 1.0;
    const c = spectralCentroid(&spec, 16000, 256);
    try std.testing.expectApproxEqAbs(@as(f32, 1000.0), c, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), spectralBandwidth(&spec, 16000, 256, c), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1000.0), spectralRolloff(&spec, 16000, 256, 0.85), 1e-4);

    // Two symmetric peaks at bin 16 (1000 Hz) and bin 32 (2000 Hz) -> centroid=1500, bw=500, rolloff(0.85)=2000
    spec[32] = 1.0;
    const c2 = spectralCentroid(&spec, 16000, 256);
    try std.testing.expectApproxEqAbs(@as(f32, 1500.0), c2, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 500.0), spectralBandwidth(&spec, 16000, 256, c2), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2000.0), spectralRolloff(&spec, 16000, 256, 0.85), 1e-4);

    // Linear ramp features -> interior delta equals exact slope (2.0)
    const feats = [_]f32{ 0, 2, 4, 6, 8, 10, 12, 1, 1, 1, 1, 1, 1, 1 };
    const d1 = try deltaFeatures(a, &feats, 2, 7, 2);
    defer a.free(d1);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), d1[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), d1[7 + 3], 1e-5);

    // Cosine fade-in / fade-out smoothly ramps endpoints to 0 while preserving middle
    var ones: [32]f32 = @splat(1.0);
    fadeInOutInplace(&ones, 8, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ones[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ones[16], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ones[31], 1e-5);

    // stftMagnitude convenience helper
    var tone: [512]f32 = undefined;
    for (&tone, 0..) |*v, i| v.* = @sin(2.0 * math.pi * 1000.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const sm = try stftMagnitude(a, &tone, .{ .n_fft = 256, .hop_length = 64, .win_length = 256 });
    defer a.free(sm.data);
    try std.testing.expectEqual(@as(usize, 129), sm.n_bins);
    try std.testing.expect(sm.n_frames > 0);
}

/// Streaming Direct Form II Transposed 2nd-order Biquad IIR filter (RBJ Audio EQ Cookbook)
/// with `f64` internal state for stability at low cutoff frequencies (e.g. 80 Hz speech HPF
/// or 50/60 Hz hum notch filters).
pub const BiquadFilter = struct {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64 = 0.0,
    z2: f64 = 0.0,

    fn validateFreq(sample_rate: u32, freq_hz: f32, q: f32) !struct { w0: f64, alpha: f64, cos_w0: f64 } {
        if (sample_rate == 0 or freq_hz <= 0.0 or q <= 0.0) return error.InvalidArgument;
        const sr: f64 = @floatFromInt(sample_rate);
        const f: f64 = freq_hz;
        if (f >= 0.5 * sr) return error.InvalidArgument;
        const w0 = 2.0 * math.pi * f / sr;
        const sin_w0 = @sin(w0);
        const cos_w0 = @cos(w0);
        return .{ .w0 = w0, .alpha = sin_w0 / (2.0 * @as(f64, q)), .cos_w0 = cos_w0 };
    }

    fn normalize(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) BiquadFilter {
        const inv = 1.0 / a0;
        return .{
            .b0 = b0 * inv,
            .b1 = b1 * inv,
            .b2 = b2 * inv,
            .a1 = a1 * inv,
            .a2 = a2 * inv,
        };
    }

    /// 2nd-order low-pass filter (`q = 0.7071` for Butterworth maximally flat response).
    pub fn lowPass(sample_rate: u32, cutoff_hz: f32, q: f32) !BiquadFilter {
        const p = try validateFreq(sample_rate, cutoff_hz, q);
        const c = 1.0 - p.cos_w0;
        return normalize(0.5 * c, c, 0.5 * c, 1.0 + p.alpha, -2.0 * p.cos_w0, 1.0 - p.alpha);
    }

    /// 2nd-order high-pass filter (`q = 0.7071` for Butterworth speech rumble removal).
    pub fn highPass(sample_rate: u32, cutoff_hz: f32, q: f32) !BiquadFilter {
        const p = try validateFreq(sample_rate, cutoff_hz, q);
        const c = 1.0 + p.cos_w0;
        return normalize(0.5 * c, -c, 0.5 * c, 1.0 + p.alpha, -2.0 * p.cos_w0, 1.0 - p.alpha);
    }

    /// 2nd-order constant-0-dB-peak band-pass filter.
    pub fn bandPass(sample_rate: u32, center_hz: f32, q: f32) !BiquadFilter {
        const p = try validateFreq(sample_rate, center_hz, q);
        return normalize(p.alpha, 0.0, -p.alpha, 1.0 + p.alpha, -2.0 * p.cos_w0, 1.0 - p.alpha);
    }

    /// 2nd-order notch (band-stop) filter (e.g. 50/60 Hz mains hum rejection).
    pub fn notch(sample_rate: u32, center_hz: f32, q: f32) !BiquadFilter {
        const p = try validateFreq(sample_rate, center_hz, q);
        return normalize(1.0, -2.0 * p.cos_w0, 1.0, 1.0 + p.alpha, -2.0 * p.cos_w0, 1.0 - p.alpha);
    }

    pub fn reset(self: *BiquadFilter) void {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub inline fn processSample(self: *BiquadFilter, x: f32) f32 {
        const xd: f64 = x;
        const y = self.b0 * xd + self.z1;
        self.z1 = self.b1 * xd - self.a1 * y + self.z2;
        self.z2 = self.b2 * xd - self.a2 * y;
        return @floatCast(y);
    }

    pub fn processInplace(self: *BiquadFilter, pcm: []f32) void {
        for (pcm) |*s| s.* = self.processSample(s.*);
    }
};

/// Remove DC bias from PCM audio in-place (SIMD `f64` mean subtraction). Returns the removed offset.
pub fn dcOffsetRemoveInplace(pcm: []f32) f32 {
    if (pcm.len == 0) return 0.0;
    var sum_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= pcm.len) : (i += 4) {
        const fv: @Vector(4, f32) = pcm[i..][0..4].*;
        sum_v += @as(@Vector(4, f64), fv);
    }
    var sum: f64 = @reduce(.Add, sum_v);
    while (i < pcm.len) : (i += 1) sum += pcm[i];
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(pcm.len)));
    const mv: Vec = @splat(mean);
    i = 0;
    while (i + VecLen <= pcm.len) : (i += VecLen) {
        const xv: Vec = pcm[i..][0..VecLen].*;
        pcm[i..][0..VecLen].* = xv - mv;
    }
    while (i < pcm.len) : (i += 1) pcm[i] -= mean;
    return mean;
}

/// Convert linear amplitude to decibels: `20 * log10(max(|amp|, 1e-10))`.
pub fn amplitudeToDb(amp: f32) f32 {
    return @floatCast(20.0 * @log10(@max(@as(f64, @abs(amp)), 1e-10)));
}

/// Convert decibels to linear amplitude: `10^(db / 20)`.
pub fn dbToAmplitude(db: f32) f32 {
    return @floatCast(math.pow(f64, 10.0, @as(f64, db) / 20.0));
}

test "BiquadFilter lowPass/highPass/bandPass/notch, dcOffsetRemoveInplace, and dB conversion" {
    // DC removal removes exact constant offset and leaves zero mean
    var biased = [_]f32{ 1.5, 2.5, 0.5, 3.5, 1.5, 2.5, 0.5, 3.5, 2.0 };
    const removed = dcOffsetRemoveInplace(&biased);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), removed, 1e-5);
    var sum: f32 = 0.0;
    for (biased) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sum / @as(f32, @floatFromInt(biased.len)), 1e-5);

    // Amplitude <-> dB
    try std.testing.expectApproxEqAbs(@as(f32, -6.0206), amplitudeToDb(0.5), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dbToAmplitude(amplitudeToDb(0.5)), 1e-5);

    // Low-pass @ 500 Hz passes 100 Hz strongly and attenuates 4000 Hz strongly at 16 kHz SR
    var low_tone: [1024]f32 = undefined;
    var high_tone: [1024]f32 = undefined;
    for (0..1024) |i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        low_tone[i] = @sin(2.0 * math.pi * 100.0 * t);
        high_tone[i] = @sin(2.0 * math.pi * 4000.0 * t);
    }
    var lpf = try BiquadFilter.lowPass(16000, 500.0, 0.7071);
    lpf.processInplace(&low_tone);
    lpf.reset();
    lpf.processInplace(&high_tone);
    try std.testing.expect(rmsEnergy(low_tone[256..]) > 0.65);
    try std.testing.expect(rmsEnergy(high_tone[256..]) < 0.05);

    // Notch @ 1000 Hz rejects 1000 Hz tone while passing 250 Hz tone
    var hum: [1024]f32 = undefined;
    for (&hum, 0..) |*v, i| v.* = @sin(2.0 * math.pi * 1000.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    var nf = try BiquadFilter.notch(16000, 1000.0, 5.0);
    nf.processInplace(&hum);
    try std.testing.expect(rmsEnergy(hum[512..]) < 0.05);

    // High-pass & band-pass constructors validate Nyquist
    _ = try BiquadFilter.highPass(16000, 80.0, 0.7071);
    _ = try BiquadFilter.bandPass(16000, 1000.0, 2.0);
    try std.testing.expectError(error.InvalidArgument, BiquadFilter.lowPass(16000, 8000.0, 0.7071));
}

/// Apply gain in decibels in-place (SIMD): `pcm[i] *= 10^(gain_db / 20)`.
pub fn applyGainDbInplace(pcm: []f32, gain_db: f32) void {
    if (pcm.len == 0 or gain_db == 0.0) return;
    const g = dbToAmplitude(gain_db);
    const gv: Vec = @splat(g);
    var i: usize = 0;
    while (i + VecLen <= pcm.len) : (i += VecLen) {
        const xv: Vec = pcm[i..][0..VecLen].*;
        pcm[i..][0..VecLen].* = xv * gv;
    }
    while (i < pcm.len) : (i += 1) pcm[i] *= g;
}

/// Mix `src` into `dst` in-place with linear gain (SIMD FMA): `dst[i] += gain * src[i]`.
pub fn mixAudioInplace(dst: []f32, src: []const f32, gain: f32) void {
    const n = @min(dst.len, src.len);
    if (n == 0 or gain == 0.0) return;
    const gv: Vec = @splat(gain);
    var i: usize = 0;
    while (i + VecLen <= n) : (i += VecLen) {
        const dv: Vec = dst[i..][0..VecLen].*;
        const sv: Vec = src[i..][0..VecLen].*;
        dst[i..][0..VecLen].* = @mulAdd(Vec, gv, sv, dv);
    }
    while (i < n) : (i += 1) dst[i] += gain * src[i];
}

/// Stitch two PCM chunks with a raised-cosine (Hann) crossfade of `min(fade_samples, a.len, b.len)`
/// samples to prevent clicks/pops across streaming TTS chunk boundaries.
pub fn crossfadeAppend(
    allocator: std.mem.Allocator,
    a: []const f32,
    b: []const f32,
    fade_samples: usize,
) ![]f32 {
    const fade = @min(fade_samples, @min(a.len, b.len));
    const total = a.len + b.len - fade;
    const out = try allocator.alloc(f32, total);
    if (total == 0) return out;

    const a_prefix = a.len - fade;
    if (a_prefix > 0) @memcpy(out[0..a_prefix], a[0..a_prefix]);
    if (fade > 0) {
        const denom: f64 = @floatFromInt(fade + 1);
        for (0..fade) |i| {
            const wb: f32 = @floatCast(0.5 * (1.0 - @cos(math.pi * @as(f64, @floatFromInt(i + 1)) / denom)));
            const wa: f32 = 1.0 - wb;
            out[a_prefix + i] = a[a_prefix + i] * wa + b[i] * wb;
        }
    }
    const b_suffix = b.len - fade;
    if (b_suffix > 0) @memcpy(out[a_prefix + fade ..], b[fade..]);
    return out;
}

/// Build a dense triangular Slaney/HTK Mel filterbank matrix `[n_mels, n_fft / 2 + 1]`.
pub fn melFilterbank(
    allocator: std.mem.Allocator,
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax_opt: ?f32,
    scale: MelScale,
) ![]f32 {
    if (sample_rate == 0 or n_fft < 2 or n_mels == 0) return error.InvalidArgument;
    const n_bins = n_fft / 2 + 1;
    const fmax = fmax_opt orelse (@as(f32, @floatFromInt(sample_rate)) * 0.5);
    if (fmax <= fmin) return error.InvalidArgument;

    const fb = try allocator.alloc(f32, n_mels * n_bins);
    @memset(fb, 0.0);

    const mel_min = hzToMel(fmin, scale);
    const mel_max = hzToMel(fmax, scale);
    const edges = try allocator.alloc(f64, n_mels + 2);
    defer allocator.free(edges);
    for (0..n_mels + 2) |m| {
        const frac = @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(n_mels + 1));
        edges[m] = melToHz(mel_min + frac * (mel_max - mel_min), scale);
    }
    const bin_hz = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(n_fft));
    for (0..n_mels) |m| {
        const left = edges[m];
        const center = edges[m + 1];
        const right = edges[m + 2];
        const enorm: f64 = if (scale == .slaney and right > left) 2.0 / (right - left) else 1.0;
        const row = fb[m * n_bins .. (m + 1) * n_bins];
        for (0..n_bins) |b| {
            const hz = @as(f64, @floatFromInt(b)) * bin_hz;
            if (hz > left and hz < center and center > left) {
                row[b] = @floatCast(((hz - left) / (center - left)) * enorm);
            } else if (hz >= center and hz < right and right > center) {
                row[b] = @floatCast(((right - hz) / (right - center)) * enorm);
            }
        }
    }
    return fb;
}

test "applyGainDbInplace, mixAudioInplace, crossfadeAppend, and melFilterbank" {
    const a = std.testing.allocator;

    var buf = [_]f32{ 1.0, -1.0, 0.5, -0.5, 0.25 };
    applyGainDbInplace(&buf, 6.0206); // ~2x amplitude
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), buf[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), buf[4], 1e-2);

    mixAudioInplace(&buf, &.{ 1, 1, 1, 1, 1 }, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), buf[0], 1e-2);

    // Crossfading two constant 1.0 chunks stays 1.0 everywhere with exact length a + b - fade!
    const c1 = [_]f32{ 1, 1, 1, 1, 1, 1 };
    const c2 = [_]f32{ 1, 1, 1, 1, 1, 1 };
    const stitched = try crossfadeAppend(a, &c1, &c2, 4);
    defer a.free(stitched);
    try std.testing.expectEqual(@as(usize, 8), stitched.len);
    for (stitched) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-5);

    // Crossfading 0.0 -> 1.0 ramps monotonically across fade region
    const z1 = [_]f32{ 0, 0, 0, 0 };
    const o2 = [_]f32{ 1, 1, 1, 1 };
    const ramp = try crossfadeAppend(a, &z1, &o2, 4);
    defer a.free(ramp);
    try std.testing.expectEqual(@as(usize, 4), ramp.len);
    try std.testing.expect(ramp[0] > 0.0 and ramp[0] < ramp[1] and ramp[1] < ramp[2] and ramp[2] < ramp[3] and ramp[3] < 1.0);

    // Mel filterbank [40, 129] has non-negative finite weights and nonzero rows
    const fb = try melFilterbank(a, 16000, 256, 40, 0.0, 8000.0, .slaney);
    defer a.free(fb);
    try std.testing.expectEqual(@as(usize, 40 * 129), fb.len);
    var total_w: f32 = 0.0;
    for (fb) |w| {
        try std.testing.expect(w >= 0.0 and math.isFinite(w));
        total_w += w;
    }
    try std.testing.expect(total_w > 0.1);
}

pub const AudioSegment = struct {
    start_sample: usize,
    end_sample: usize,
};

pub const VadConfig = struct {
    frame_ms: u32 = 20,
    threshold_db: f32 = -35.0,
    min_speech_ms: u32 = 150,
    min_silence_ms: u32 = 300,
    pad_ms: u32 = 50,
};

/// Zero-dependency energy Voice Activity Detector returning merged, padded active speech segments.
/// Bridges short internal pauses `< min_silence_ms` and discards brief clicks `< min_speech_ms`.
pub fn vadEnergySegments(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    cfg: VadConfig,
) ![]AudioSegment {
    if (sample_rate == 0 or cfg.frame_ms == 0) return error.InvalidArgument;
    if (pcm.len == 0) return allocator.alloc(AudioSegment, 0);

    const frame_len: usize = @max(1, (@as(usize, sample_rate) * cfg.frame_ms) / 1000);
    const min_speech_samples: usize = (@as(usize, sample_rate) * cfg.min_speech_ms) / 1000;
    const min_silence_samples: usize = (@as(usize, sample_rate) * cfg.min_silence_ms) / 1000;
    const pad_samples: usize = (@as(usize, sample_rate) * cfg.pad_ms) / 1000;
    const thresh = dbToAmplitude(cfg.threshold_db);

    var raw: std.ArrayList(AudioSegment) = .empty;
    defer raw.deinit(allocator);

    var in_speech = false;
    var seg_start: usize = 0;
    var pos: usize = 0;
    while (pos < pcm.len) : (pos += frame_len) {
        const end = @min(pcm.len, pos + frame_len);
        const active = rmsEnergy(pcm[pos..end]) >= thresh;
        if (active and !in_speech) {
            in_speech = true;
            seg_start = pos;
        } else if (!active and in_speech) {
            in_speech = false;
            try raw.append(allocator, .{ .start_sample = seg_start, .end_sample = pos });
        }
    }
    if (in_speech) {
        try raw.append(allocator, .{ .start_sample = seg_start, .end_sample = pcm.len });
    }
    if (raw.items.len == 0) return allocator.alloc(AudioSegment, 0);

    // Bridge gaps shorter than min_silence_samples
    var merged: std.ArrayList(AudioSegment) = .empty;
    defer merged.deinit(allocator);
    try merged.append(allocator, raw.items[0]);
    for (raw.items[1..]) |seg| {
        const last = &merged.items[merged.items.len - 1];
        if (seg.start_sample <= last.end_sample + min_silence_samples) {
            last.end_sample = @max(last.end_sample, seg.end_sample);
        } else {
            try merged.append(allocator, seg);
        }
    }

    // Filter out short bursts, apply padding, and re-merge any padded overlaps
    var out: std.ArrayList(AudioSegment) = .empty;
    errdefer out.deinit(allocator);
    for (merged.items) |seg| {
        if (seg.end_sample - seg.start_sample < min_speech_samples) continue;
        const ps = if (seg.start_sample > pad_samples) seg.start_sample - pad_samples else 0;
        const pe = @min(pcm.len, seg.end_sample + pad_samples);
        if (out.items.len > 0 and ps <= out.items[out.items.len - 1].end_sample) {
            out.items[out.items.len - 1].end_sample = @max(out.items[out.items.len - 1].end_sample, pe);
        } else {
            try out.append(allocator, .{ .start_sample = ps, .end_sample = pe });
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Extract an F0 fundamental frequency contour (Hz per frame; `0.0` for unvoiced/silent frames)
/// across a full utterance using `estimatePitchYin`.
pub fn pitchTrackYin(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    frame_len: usize,
    hop_len: usize,
    fmin: f32,
    fmax: f32,
    threshold: f32,
) ![]f32 {
    if (frame_len < 8 or hop_len == 0 or sample_rate == 0 or fmin <= 0.0 or fmax <= fmin) return error.InvalidArgument;
    if (pcm.len < frame_len) return allocator.alloc(f32, 0);
    const n_frames = (pcm.len - frame_len) / hop_len + 1;
    const f0 = try allocator.alloc(f32, n_frames);
    errdefer allocator.free(f0);
    for (0..n_frames) |i| {
        const start = i * hop_len;
        f0[i] = (try estimatePitchYin(allocator, pcm[start .. start + frame_len], sample_rate, fmin, fmax, threshold)) orelse 0.0;
    }
    return f0;
}

test "vadEnergySegments splits utterances cleanly and pitchTrackYin tracks 220Hz contour" {
    const a = std.testing.allocator;
    // 1.0s @ 16kHz: silence [0..200ms], tone1 [200..450ms], silence [450..700ms], tone2 [700..900ms], silence [900..1000ms]
    const pcm = try a.alloc(f32, 16000);
    defer a.free(pcm);
    @memset(pcm, 0.0);
    for (3200..7200) |i| pcm[i] = 0.5 * @sin(2.0 * math.pi * 220.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    for (11200..14400) |i| pcm[i] = 0.5 * @sin(2.0 * math.pi * 220.0 * @as(f32, @floatFromInt(i)) / 16000.0);

    const segs = try vadEnergySegments(a, pcm, 16000, .{
        .frame_ms = 20,
        .threshold_db = -25.0,
        .min_speech_ms = 100,
        .min_silence_ms = 150,
        .pad_ms = 20,
    });
    defer a.free(segs);
    try std.testing.expectEqual(@as(usize, 2), segs.len);
    try std.testing.expect(segs[0].start_sample <= 3200 and segs[0].end_sample >= 7200);
    try std.testing.expect(segs[1].start_sample <= 11200 and segs[1].end_sample >= 14400);

    const f0 = try pitchTrackYin(a, pcm[3200..7200], 16000, 1024, 512, 80.0, 500.0, 0.15);
    defer a.free(f0);
    try std.testing.expect(f0.len >= 5);
    for (f0) |hz| try std.testing.expectApproxEqAbs(@as(f32, 220.0), hz, 2.0);
}
