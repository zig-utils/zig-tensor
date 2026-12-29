//! Spectral transforms for TTS & ASR: arbitrary-length real/complex DFT/FFT/iFFT (radix-2
//! Cooley-Tukey + exact small-N mixed/direct DFT for `n_fft=20` in Kokoro-82M iSTFTNet),
//! center-padded STFT, overlap-add iSTFT matching `torch.istft(..., center=True)`, and
//! Slaney/HTK Mel filterbanks.
const std = @import("std");
const math = std.math;

pub const Complex = struct {
    re: f32,
    im: f32,
};

pub const WindowKind = enum {
    hann,
    hamming,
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
        const wlen_re: f32 = @floatCast(@cos(ang));
        const wlen_im: f32 = @floatCast(@sin(ang));
        var i: usize = 0;
        while (i < n) : (i += len) {
            var w_re: f32 = 1.0;
            var w_im: f32 = 0.0;
            const half = len >> 1;
            for (0..half) |k| {
                const u = buf[i + k];
                const v0 = buf[i + k + half];
                const v_re = v0.re * w_re - v0.im * w_im;
                const v_im = v0.re * w_im + v0.im * w_re;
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

/// Real forward FFT: `in[n_fft]` -> `out[n_fft/2 + 1]` complex bins.
/// Handles power-of-2 sizes via radix-2 FFT and arbitrary sizes (such as Kokoro's `n_fft = 20`)
/// via exact pre-twiddled DFT.
pub fn rfft(allocator: std.mem.Allocator, in: []const f32, out: []Complex) !void {
    const n = in.len;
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
    if (cfg.n_fft == 0 or cfg.hop_length == 0) return error.InvalidArgument;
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

    const out = try allocator.alloc(Complex, n_bins * n_frames);
    errdefer allocator.free(out);

    const pcm_len_i: isize = @intCast(pcm.len);
    const pad_i: isize = @intCast(pad);

    for (0..n_frames) |f| {
        const start_i: isize = @as(isize, @intCast(f * cfg.hop_length)) - pad_i;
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
        try rfft(allocator, frame_buf, spec_tmp);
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

    for (0..n_frames) |f| {
        for (0..n_bins) |b| frame_spec[b] = spec[b * n_frames + f];
        try irfft(allocator, frame_spec, cfg.n_fft, frame_pcm);
        const base = f * cfg.hop_length;
        for (0..cfg.n_fft) |i| {
            const w = win[i];
            y[base + i] += frame_pcm[i] * w;
            win_sum[base + i] += w * w;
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

    const out = try allocator.alloc(f32, n_mels * s.n_frames);
    for (0..n_mels) |m| {
        const frow = fb[m * s.n_bins .. (m + 1) * s.n_bins];
        for (0..s.n_frames) |f| {
            var energy: f64 = 0.0;
            for (0..s.n_bins) |b| {
                const c = s.data[b * s.n_frames + f];
                const mag = @sqrt(@as(f64, c.re) * @as(f64, c.re) + @as(f64, c.im) * @as(f64, c.im));
                energy += @as(f64, frow[b]) * mag;
            }
            out[m * s.n_frames + f] = @floatCast(@log(@max(energy, 1e-5)));
        }
    }
    return .{ .data = out, .n_mels = n_mels, .n_frames = s.n_frames };
}

fn hzToMel(hz: f64, scale: MelScale) f64 {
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

fn melToHz(mel: f64, scale: MelScale) f64 {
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
